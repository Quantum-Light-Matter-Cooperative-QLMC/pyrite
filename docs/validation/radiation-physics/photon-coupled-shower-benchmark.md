# Contiguous tungsten photon–charged shower benchmark

The benchmark compares CPU PyRITE with a patched Geant4 11.4.2 TestEm5
`empenelope` reference for 4 MeV normal-incidence pencils on a 4 mm thick
tungsten slab. An incident-photon case isolates charged feedback from the
bremsstrahlung source. An incident-electron case exercises the production
aperture selector with its weighted bremsstrahlung source. The reference
uses the TestEm5 transport example and the Geant4 Penelope electromagnetic
models. [TestEm5 v11.4.2](https://github.com/Geant4/geant4/tree/v11.4.2/examples/extended/electromagnetic/TestEm5),
[Geant4 Penelope models](https://geant4.web.cern.ch/documentation/dev/prm_html/PhysicsReferenceManual/electromagnetic/introduction/penelope.html).

## Matched scenes and controls

The slab has a 50 mm × 50 mm footprint. Ideal 100 mm × 100 mm square
apertures are centred on the beam axis in vacuum, 100 mm from the nearest
slab surface. The photon case scores transmission and reflection. The
electron case scores transmission and selects only primary bremsstrahlung
roots and their descendants. Direct means an uncollided incident photon or
an uncollided primary bremsstrahlung photon, respectively. All other
selected hits contribute to the redistributed category. Geant4 uses
unchanged energy and direction as its proxy for an uncollided photon.
PyRITE records transport lineage and interaction history.

The Geant4 reference enables fluorescence, Auger cascades and PIXE with
de-excitation cuts ignored. Its nominal 1 nm range cut converts to 990 eV
for photons, electrons and positrons in tungsten. The charged tracking
settings are 10 keV for the photon pencil and 1 keV for the electron pencil.
PyRITE scores photons from 1 keV. Feedback-disabled controls discard charged
daughters of the selected photon shower. PyRITE shares source histories
across the on/off pair, and Geant4 uses independent streams.

## Estimator and decisions

For one energy window, aperture and category, let $C_b$ be the sum of
selected photon weights in history block $b$, and $n_b$ its incident primary
count. Geant4 entries have unit weight. Each block retains its full exposure,
including primaries that score zero. For $B$ equal-exposure blocks, define

$$
x_b = \frac{C_b}{n_b},
\qquad
\widehat{Y} = \frac{1}{B}\sum_b x_b,
\qquad
s_Y^2 = \frac{\sum_b (x_b - \widehat{Y})^2}{B(B-1)}.
$$

The yield is photons per incident primary. Bin widths, solid angle and
proposal count do not enter that normalization. The transmission geometry
in vacuum gives unit acceptance for the uncollided incident photon and no
direct reflection. With feedback disabled in both arms, the expected
on/off increment is zero.

Sum all selected bins before estimating a window's uncertainty. Estimate
the PyRITE increment from paired block differences to preserve covariance.
For the independent Geant4 arms, add the two variance estimates. The engines
use independent streams, so their comparison standard error $s$ combines
both estimates in quadrature. A covered observable passes when

$$
\lvert Y_{\mathrm P} - Y_{\mathrm G}\rvert
\leq \max(\tau \lvert Y_{\mathrm G}\rvert, 3s).
$$

The incident-photon protocol requires at least 1,000 Geant4 hits per gate.
It uses $\tau=0.02$ for direct transmission and $\tau=0.10$ for
redistributed transmission at 100–504 and 520–1000 keV and for
redistributed 504–520 keV on both apertures. That last window must show a
positive on/off increment exceeding five standard errors in each engine
on at least one common aperture.

The held-out electron protocol requires 768 PyRITE primaries and 2.4 million
Geant4 primaries per arm, with 1,000 Geant4 feedback-on redistributed hits
in 504–520 keV. It applies $\tau=0.10$ to the feedback increment in that
window and the direct and redistributed yields above 100 keV. The increment
must exceed five standard errors in both engines. The electron protocol
was frozen after sizing and before the held-out array.

## Results and scope

| Source | QLMC array | PyRITE primaries per arm | Geant4 primaries per arm | Gate result |
| --- | ---: | ---: | ---: | --- |
| Incident photon | 22995 | 100,000 | 1,000,000 | 5/5 pass, both apertures show feedback |
| Incident electron | 23151 | 768 | 2,400,000 | 3/3 pass, feedback is 5.51 and 14.57 standard errors |

The photon reference sensitivity arm changed the charged production cut
from 1 to 300 nm with the tracking setting held fixed. The largest shift
among the five aperture gates was 1.82% or 1.10 combined standard errors.
The nominal photon job log confirms a 10 keV minimum kinetic energy
for e±. A separate TestEm5 smoke run (22917) launched 100 positrons
at 5 keV in W under that setting. It recorded 45 unscattered
annihilation-tagged photons at 510.99891 keV and reported a mean
deposition-plus-leakage energy of 1.027 MeV per history, consistent
with the incident kinetic energy plus the annihilating rest energies.
The smoke record gives aggregate deposition and no separate tally of
the terminal kinetic-energy contribution. Its compressed log SHA-256
is `1e549ed28efde92a75e6682049439275d7c52e4d8bc8e5449893ea6567c149d4`.

In the electron case the redistributed yield above 100 keV differed by
10.37% and met the frozen three-standard-error limit. Its 504–520 keV
feedback window had 1,132 Geant4 feedback-on redistributed hits.

The 504–520 keV window includes its lower edge and excludes its upper
edge. It includes scattered continuum. The photon creator
replay (23065) separately gave annihilation-origin yields of 0.007170
versus 0.007628 in reflection and 0.006990 versus 0.007408 in transmission,
per incident photon. The photon energy accounting also remains a diagnostic.
The reference adds $2m_ec^2$ for each escaping secondary positron to its
charged leakage, while PyRITE accounts for terminal binding and signed
transition energy in separate ledger terms. Both engines account for the
incident energy with feedback on under their respective conventions.

The scope is the stated CPU transport, geometry, aperture integrals and
energy windows at 4 MeV. Different electron-source bremsstrahlung and
charged-secondary models remain part of the cross-code comparison. The
electron run uses the nominal reference cut. The cut sensitivity result
applies to the incident-photon configuration at fixed tracking cutoff.
The named-filter geometry,
spatial or spectral shapes within a gate, and GPU transport remain outside
this evidence. Filter qualification is tracked in
[issue #2063](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/2063).

Compact history blocks, report decisions and provenance are in the
`coupled-contiguous-results/` and `coupled-electron-contiguous-results/`
directories under `checks/photon_full_track/`. The regression tests
replay both comparisons from these records.

## Independent replay

A fresh-context verifier derived the block normalization and uncertainty
before reading the reducer. An independent replay from the retained records
matched all eight gate limits and decisions. The replay also checked seed
pairing and separation, committed artifact hashes, the incident-photon shard
manifests and the electron deployment hashes. In the Geant4 photon case,
the maximum absolute nominal energy residual was 75.92 μeV per 500-primary
block. The electron Geant4 raw-log hashes match the retained manifests.
Raw logs remain on the cluster. The regression tests replay reduced
measurements from the recorded runs.

The verifier returned `rederived`. The pinned, passing replay tests support
the ledger status `anchored` for this scoped measurement.
