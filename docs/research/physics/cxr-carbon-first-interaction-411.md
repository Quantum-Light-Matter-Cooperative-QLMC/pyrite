# PXR/CBS downstream carbon filter: conditional first-interaction check (#411)

**Status:** Research-only geometry, EPDL2025 channel rates and exact
first-interaction bookkeeping. This is a follow-on to
[`cxr-boundary-photon-source.md`](cxr-boundary-photon-source.md), **not** a
physical PXR/CBS boundary source, a photon tracker, or a fluorescence/scatter
prediction. No CXR default, production `Result`, photon tracker admission, or
validation status changes.

## What this check resolves

The proposed h-BN (921 nm), 20 keV electron, 17° tilt, 130° azimuth,
flight-incoherent combined PXR/CBS, 0.25–1.5 keV study uses a **chosen**
0.5 µm carbon filter. Before claiming the detector receives a meaningful
scattered-in or fluorescent component, determine its actual material optical
depths in this energy band. We use EPDL2025 integrated photon interaction
cross sections, already the project's narrow-beam removal data, for a separately
**assumed** amorphous-carbon density of 2.0 g/cm³ (not an experimental
measurement of a particular foil). The geometry check chooses a finite
4 mm-radius plate 10 mm downstream of the sample and the prescribed
2.922 mm-radius ideal disk 20 mm from the sample, both normal to the detector
axis. The latter subtends ~0.066 sr **from the sample center**. The plate
radius/offset are additional numerical study parameters, not published ones.

For carbon atomic number density $n$ in Å$^{-3}$, EPDL cross section
$\sigma_k(E)$ in Å$^2$, and actual geometric path $\ell$ in mm,

$$
 \mu_k(E)\ [{\rm mm}^{-1}] = 10^7 n\sigma_k(E),\qquad
 \tau=\ell\sum_k\mu_k,\quad P_0=e^{-\tau},\qquad
 P_{1,k}=\frac{\mu_k}{\sum_j\mu_j}\left(1-e^{-\tau}\right).
$$

The last quantity is the probability the **first interaction** occurs through
channel $k$ before the ray leaves the plate. The five channels are EPDL
photoelectric, Rayleigh (`coherent`), Compton (`incoherent`), nuclear-field pair
and electron-field pair; the pair terms vanish in the stated soft-X-ray band.
For zero total attenuation, $P_0=1$ and all $P_{1,k}=0$. The partition is
nonnegative and $P_0+\sum_kP_{1,k}=1$ to rounding precision. `-expm1(-tau)`
protects thin-filter numerical accuracy. This treats independent-atom EPDL
cross sections, **not** coherent lattice diffraction.

The finite-cylinder intersection accounts for side exits and tangent rays;
blindly using $0.5\,\mathrm{µm}/|\cos\theta|$ overestimates grazing paths
that leave the plate radially. A front-sided ray/detector-disk intersection
provides the direct vacuum acceptance. The reference optical-depth table
printed by the script uses the sample center as a **geometry-only axis probe**.
It is not a claimed origin distribution for escaped PXR/CBS.

## Three controls and what cannot yet be inferred

Given a **separately derived** validated joint set of escaped boundary cells
$(\mathbf x_j,E_j,\hat{\mathbf n}_j,w_j)$ (weights already photons per
incident electron), the analysis-only `boundary_controls` calculates:

- **Vacuum:** $\sum_{j\in\mathrm{detector\ hit}}w_j$.
- **Plate with collisions disabled:** the **same** geometric sum, not the
  narrower Beer–Lambert transmission. This is a necessary identity control.
- **Plate, uncollided direct:**
  $\sum_{j\in\mathrm{hit}}w_j\exp(-\tau_j)$.

It also tabulates $\sum_jw_j P_{1,k,j}$ across **all source directions** that
intersect the plate, including those outside the detector's direct cone. These
are nonnegative *budgets for first interactions*, not detector yields. The
Rayleigh/Compton first-interaction budgets are loose upper bounds on the number
of singly initiated scattered photons that could *possibly* enter the detector;
they are **not** angular redistribution probabilities. The photoelectric
budget is **not** fluorescence: EADL transition yields, competing Auger decay,
secondary escape, and detector response have not been applied. Neither bound
includes subsequent collisions or electron feedback. The direct uncollided
population is disjoint from first-interacted photons, so no total is counted
twice. The finite plane distance clips interaction events beyond the detector
plane when that plane is ahead of the ray.

This check cannot yet provide physically meaningful absolute numbers for
source-weighted detector counts: `mc_cxr_spectrum` contains only an escaped
energy/angle marginal and **cannot** fill in the missing exit positions,
polarization/coherence, or finite-distance wave propagation. The actual
boundary measure and vacuum source closure remain separate scientific gates;
not even a correct plate calculation supplies them.

For the axial probe the dimensionless total optical depths at 250, 280,
290, 500, 1000 and 1500 eV respectively were 0.34607, 0.26398, 5.1286,
1.4127, 0.22096 and 0.070054 (rounded diagnostic output). Thus the
uncollided probability drops from 0.768 to 0.00593 between the two
edge probes. A single thin-plate approximation fails across this band.
These deterministic values use the assumed density above and carry no
sampling uncertainty. They do not constrain the actual foil density.

## Reproduction and next gate

Run `pixi run python checks/cxr_filter_first_collision_411.py` after fetching
the pinned EPDL tables (`pixi run pyrite tables fetch epdl`). It prints EPDL
optical depths, uncollided probabilities and first-interaction partitions at
250, 280, 290, 500, 1000 and 1500 eV, straddling the carbon K edge. These
numbers are calculated at runtime from the active pinned table; no
hand-entered attenuation constants or purported physics results are shipped.
Run the CPU-only contract tests with
`pixi run pyrite-dev test tests/checks/test_cxr_filter_first_collision_411.py`.
The script requires no CXR photon source and does not launch photon transport.

To move beyond this slice, (1) establish a physically supported joint boundary
measure (or document a no-go for a positive radiance at the demanded spatial
resolution), (2) close its vacuum angular marginal against the combined
PXR/CBS scorer with finite-distance/wave-validity criteria, and **only then**
(3) run position-sensitive, off-cone and shadowed physical scattering studies
with polarization and uncertainty controls, comparing full hits and a
separately validated conditional estimator. Do not infer detector fluorescence
yields from a carbon photoelectric interaction probability.

## Synthetic disk comparison (#2080)

**Use conditional scoring for this one-interaction test. Keep physical
CXR redistribution disabled.** The [single-flight counterexample](cxr-boundary-photon-source.md#one-h-bn-flight-rules-out-sharp-wigner-crossings-2078)
precludes the proposed sharp positive source under its coherence assumptions.
There is no admitted joint h-BN crossing law here. The following numbers are
per **synthetic primary**, each supplying one already escaped, unpolarized
photon. They cannot be rescaled to counts per electron.

Run `pixi run --locked python -m checks.cxr_detector_2080` with the pinned
EPDL and EADL tables. The [independent derivation](../../validation/detectors/cxr-photon-detector-estimator.md)
specifies the probability laws. In brief, use equal masses at 290, 500,
1000 and 1450 eV from the origin and uniform solid angle through slope
0.35 around the 119° axis. Reuse the #411 angular rule with the exact disk
rim as the ring boundary. Use 2 × 4 inner and 4 × 8 outer nodes, then double
both orders (40 and 160 nodes). For off-cone and weak-direct controls,
change the inner mass to zero and 0.00001 respectively. Keep the proposal
fixed and weight by target over proposal, including zero-weight misses.

Both arms stratify energies, first channels and K lines, sharing incident
nodes and conditional collision depths. Ordinary hits sample uncollided
survival and actual sphere directions, disk intersections and daughter
survival. The hybrid sums the uncollided quadrature once and samples a
uniform disk point for each interacted branch. It never adds an ordinary
hit to that score. Radiator escape is already in the input. A second plate
interaction removes the daughter. The 2048 equal cosine cells use
midpoint Rayleigh and Compton shapes with free recoil. This excludes
multiple scattering, Doppler broadening, charged feedback, polarization
correlations and sensor response. In particular, a thick optical depth
near the K edge does not justify truncating physical transport.

### Counts and uncertainty

The table gives 250–1500 eV integrals on 160 nodes with one Monte Carlo
standard error. The hybrid direct column is deterministic for this
quadrature. Vacuum and disabled rows agree exactly within each arm.

| Control | Ordinary total | Hybrid direct | Hybrid redistributed | Hybrid total |
| --- | ---: | ---: | ---: | ---: |
| Vacuum or disabled | 0.18507 ± 0.00136 | 0.1871112 | 0 | 0.1871112 |
| Plate | 0.09103 ± 0.00071 | 0.09232195 | (1.43651 ± 0.00038) × 10⁻⁵ | 0.09233632 |
| Off cone | (1.398 ± 0.018) × 10⁻⁵ | 0 | (1.4176 ± 0.0024) × 10⁻⁵ | 1.4176 × 10⁻⁵ |
| Weak direct | (1.884 ± 0.018) × 10⁻⁵ | 4.9341 × 10⁻⁶ | (1.4176 ± 0.0024) × 10⁻⁵ | 1.9110 × 10⁻⁵ |

Hybrid total and redistributed errors coincide. In the plate arm ordinary
hits gave $(1.428\pm0.016)\times10^{-5}$ redistributed photons. Across
both grids and all five controls, direct, redistributed and total
differences in each bin and the band were within 2.05 paired standard
errors. This compares estimators at fixed discretization. It gives no
bound on the underlying model error.

The #411 finite-cylinder reference gives first-event budgets 0.510139
(photoelectric), 8.0353 × 10⁻⁵ (Rayleigh), 9.3016 × 10⁻⁷ (Compton)
and zero (pair). The respective detected contributions are
1.2639 × 10⁻⁵ from K fluorescence, 1.7232 × 10⁻⁶, 2.7666 × 10⁻⁹
and zero. Even off cone, Rayleigh alone gives 1.6724 × 10⁻⁶ with zero
direct. The check compares direct quadrature with cylinder clipping and
bounds each mean by its first-event budget allowing six sampling errors.

### Scoring cost

Linux CPU FP64, Core i7-13620H, Python 3.13.18 and NumPy 2.5.5.
Use Philox seed 2080 for warm-up and 2081–2085 for five alternating
pairs of 16,384 draws each. Separate source and detector streams preserve
pairing. Time proposal construction, sampling, navigation, table queries
and scoring. Exclude imports, cold table loads, independent budget checks
and reporting. Measure peak traced allocations in a separate warm replay.
Pool draws, summing correlated contributions before computing standard
errors. Relative FOM is squared mean divided by squared standard error
and summed wall seconds. Zero sampling variance gives an undefined FOM.
There is no electron variance here.

| Plate nodes | Ordinary ms, median (range) | Hybrid ms, median (range) | Peak MiB, ordinary / hybrid | Redistributed FOM per second, ordinary / hybrid |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 34.9 (33.8–36.6) | 43.4 (42.8–46.2) | 6.01 / 6.33 | 4.37 × 10⁴ / 6.45 × 10⁷ |
| 160 | 32.0 (31.9–32.6) | 39.7 (39.3–40.0) | 6.03 / 6.34 | 4.72 × 10⁴ / 7.14 × 10⁷ |

At 40 nodes the hybrid redistributed mean was 1.43648 × 10⁻⁵.
At 160 nodes the extra 24% median time bought about 1500 times the
redistributed band FOM. The gain fell to about 48 times for off-cone
and weak-direct illumination. The table below gives plate bin means per
synthetic primary per eV. The program also prints each arm's errors,
paired differences, totals and FOM for every bin and band.

| eV | Hybrid direct | Hybrid redistributed ± SE | Redistributed FOM ratio, hybrid / hits |
| --- | ---: | ---: | ---: |
| 250–288 | 0 | (3.32610 ± 0.00086) × 10⁻⁷ | 2056 |
| 288–400 | 2.40871 × 10⁻⁶ | (2.342 ± 0.021) × 10⁻¹¹ | 188 |
| 400–750 | 3.23012 × 10⁻⁵ | (6.271 ± 0.011) × 10⁻¹⁰ | 286 |
| 750–1200 | 8.32454 × 10⁻⁵ | (1.5947 ± 0.0011) × 10⁻⁹ | 860 |
| 1200–1500 | 1.44288 × 10⁻⁴ | (2.6208 ± 0.0017) × 10⁻⁹ | 757 |

As a separate angular-only baseline, rerunning
`pixi run --locked python -m checks.cxr_aperture_411` on the two #411
h-BN batches (421–436 and 437–452) at 0.066 sr gave full-sphere hit FOM
0.0096 and 0.0021 relative to 12-node continuous direct scoring.
At 4, 12 and 32 fixed-cone nodes the targeted ratios were respectively
0.36, 0.80, 1.34 and 0.35, 0.78, 1.31. This resolution dependence and
the missing joint source prevent extrapolating the synthetic gain to
production. Retain the continuous direct path and require an admitted
source and a multi-interaction comparison before changing it.
