# Measured bremsstrahlung from lead at 4°

Faddegon, Ross, and Rogers measured the absolute photon spectrum at 4° from a
thick Pb cylinder. The incident electron energy is 15.18 MeV after recalibration.
The measurement is the reference for [issue #1042]. This record establishes
the experimental reference and its scope. An exploratory PyRITE pilot is
reported below.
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
stainless steel mass fractions are C 0.007, Si 0.01, Cr 0.18, Mn 0.018,
Fe 0.693, and Ni 0.09. These are rounded source values.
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

CERN geant-val record 348438 identifies the beam as 15.18 MeV electrons, the
target as Pb, and the angle as 4°. Its article metadata names the 1990
forward study. The 4° angular scan belongs to the 1991 study. The raw JSON is
preserved at `checks/faddegon_pb/geant-val-348438.json` with SHA-256
`52e2fbfb3cc430af52b3b09aca0c2ae75399842776a18bdc147d89d32de0bfaf`.
[CERN numerical record] · [1991 measurement]

The export gives 56 photon-energy centers and symmetric ordinate errors.
Its horizontal error fields are zero. LA-13440 Appendix B gives a candidate
energy grid for rebinning, with a 0.140 MeV first edge and a 0.145 MeV photon
cutoff. The grid reproduces the exported centers to their stated precision
through several MeV, with small departures and extra CERN bins toward the
endpoint. Using the CERN ordinates and the variable-width grid through
15.63 MeV gives 1.996 photons per sr per incident electron, within 0.3% of the
4° yield in LA-13440 Table I, **1.99 photons per sr per incident electron**, with a **5%**
experimental standard uncertainty. [LA-13440, Table I and Appendix B]

CERN stores all visible ordinate errors under its systematic fields. The
export supplies no covariance or definition of how these errors relate to
the absolute yield uncertainty. Use the 5% uncertainty for the integrated
observable. Retain the ordinate errors for pointwise reporting and avoid
treating them as independent samples for a global fit. The endpoint bins
above the nominal incident energy remain in the raw record. Interpreting
those bins requires the original response and binning convention.
[CERN numerical record] · [2008 benchmark, Sections II.A–B] · [LA-13440, Table I and Appendix B]

## PyRITE pilot protocol

The initial transport preflight stopped at the Ti exit window because the
coupled cascade required shell inputs for Ti, air, stainless steel, and Pb.
[Transport prerequisite] supplies those inputs and verifies the coupled energy
ledgers through a representative Faddegon stack.

`checks/faddegon_pb/pilot.py` uses the nominal 15.18 MeV beam and samples
a uniform disk of diameter 0.35 cm. It follows explicit charged and photon
histories through the upstream material, the target, and downstream vacuum.
It uses bundled catalog compositions and a square footprint of side
3.166 cm. Beam energy spread, the cylindrical boundary,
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

## Remote pilot results

CPU array **22031** completed all eight shards with **1,024 incident
electrons**. The yields integrate above 145 keV and are in photons per
steradian per incident electron. The Monte Carlo standard errors use
the sample variance across primaries.

| Distance | Angular interval | Photon count | Yield ± MC standard error |
|---:|---:|---:|---:|
| 1 m | 3.5°–4.5° | 3 | 0.383 ± 0.221 |
| 1 m | 3.75°–4.25° | 1 | 0.255 ± 0.255 |
| 3.4 m | 3.75°–4.25° | 1 | 0.255 ± 0.255 |

The 4° measurement is **1.99 ± 0.10** in the same units (experimental
standard uncertainty). The broad-ring pilot yield was lower. With three
counts and the approximate apparatus geometry, the pilot cannot establish
agreement at the experimental precision or resolve the effect of ring width
and scoring distance. The shared histories make the three rows correlated.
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

## Production continuum

For the main comparison, use the production BremsLib track-length estimator
at 4°. It scores the expected photon number from the differential cross
section along the charged tracks, including segment-averaged attenuation on
the ray to the observer. Sampled hard bremsstrahlung still changes the charged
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
comparison to the coupled pilot.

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

[Transport prerequisite]: https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1887
[issue #1042]: https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1042
[1991 measurement]: https://doi.org/10.1118/1.596667
[2008 benchmark, Sections II.A–B]: https://pmc.ncbi.nlm.nih.gov/articles/PMC2736754/
[CERN numerical record]: https://geant-val.cern.ch/api/get/348438
[LA-13440, Table I and Appendix B]: https://mcnp.lanl.gov/pdf_files/TechReport_1999_LANL_LA-13440_GiergaAdams.pdf
