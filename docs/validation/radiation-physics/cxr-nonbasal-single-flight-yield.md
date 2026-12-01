# Non-basal single-flight CXR yield

This check for [#1486](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1486)
compares six-member positive-$l$ orbits of (102), (112), and (101) in HOPG and
h-BN. The fixed hexagonal orientation has the incident electron along $+c$,
zero crystal roll, and a detector at $119^\circ$ in the $xz$ plane. The
kinetic energy is 100 keV and the straight flight is 10 µm. Refraction and
absorption are suppressed in the comparison to isolate the emission amplitude
and line weight. The two calculations share the material inputs $\chi_g$,
$U_g$, and projected thermal factors, so the comparison tests the emission
calculation conditional on those inputs. h-BN uses the catalog scalar thermal
fallback carried by the Phase I calculation.

## Independent derivation

[Shi et al. (2024), Supplementary Information](https://static-content.springer.com/esm/art:10.1038%2Fs41467-024-52050-w/MediaObjects/41467_2024_52050_MOESM1_ESM.pdf),
Eqs. (S8) and (S14)–(S17), supply the field and the two perturbative
time orderings. Write electron momenta in energy units ($c\mathbf p$) and use
the reciprocal-vector sign in which the lattice receives
$\mathbf G=\hbar c\mathbf g$. For an outgoing photon of energy $E$ and
direction $\mathbf n$, the electron momenta are

$$
p_s=p_i-G,\qquad p_b=p_i-E n,\qquad p_f=p_i-G-E n.
$$

The subscripts $s$ and $b$ denote scattering first and photon emission first.
Solve $E_f+E=E_i$ directly with $E_a=\sqrt{(mc^2)^2+p_a^2}$. Use the
spinless convective transition current $J(a,b)=(p_a+p_b)/(E_a+E_b)$ for each
pair of states. It preserves the longitudinal continuity identity
$(p_a-p_b)\cdot J(a,b)=E_a-E_b$ and keeps the deflection term in the classical
limit. This specializes the SI's two-ordering formula with momentum-dependent
currents. Its constant-initial-spinor approximation would instead put the
incident velocity in every current.

Set $k=E n/(\hbar c)$ and $q=k+g$. For each real transverse polarization
$\epsilon$, Eq. (S8) gives the dressed-mode factor
$D_\epsilon=(|k|^2\epsilon-q(q\cdot\epsilon))/(|q|^2-|k|^2)$.
The PXR amplitude is $\chi_g D_\epsilon\cdot J(i,f)$ up to a common Fourier
conjugation. The electron's screened potential energy has coefficient $-U_g$
in this convention. The CB amplitude is therefore

$$
A_{\mathrm{CB},\epsilon}=
-U_g\epsilon\cdot
\left[\frac{J(s,f)}{E_i-E_s}
      +\frac{J(i,b)}{E_f-E_b}\right].
$$

The two amplitudes add for each polarization at the same final momentum.
The six distinct reciprocal vectors of each orbit have distinct final
electron transverse momenta, so their intensities add. The vacuum mode
normalization and photon density of states give
$\alpha E/(4\pi^2)$ times $|A_\epsilon|^2$ times
$(T/\hbar)^2\operatorname{sinc}^2[(E_f+E-E_i)T/(2\hbar)]$, where
$T=L/(\beta c)$ and $\operatorname{sinc}x=\sin x/x$.
The line integral uses
$\int_{-\infty}^{\infty}(\sin x/x)^2\,dx=\pi$ and the mass-shell derivative
$1-p_f\cdot n/E_f$. This yields the area per electron per steradian

$$
Y_g=\frac{\alpha E L}{2\pi\hbar c\,\beta\,(1-p_f\cdot n/E_f)}
\sum_\epsilon|A_{\mathrm{PXR},\epsilon}+A_{\mathrm{CB},\epsilon}|^2.
$$

The amplitudes are dimensionless, with the potential measured in eV and
each intermediate denominator in eV. The weight is dimensionless since
$\hbar c$ is in eV Å. The mass-shell slope is positive for a massive
electron. The yield vanishes when both couplings vanish and scales linearly
with flight length in the narrow-line limit. A common amplitude sign or
conjugation leaves each intensity invariant, while changing only the
potential sign changes the interference term. These checks apply away from
the real intermediate-state and photon-diffraction poles.

## Comparison

The independent calculation uses an analytic hexagonal reciprocal basis,
a scalar root solve, explicit transverse polarization vectors, and the two
intermediate states. Production uses the closed recoil root, algebraically
combined time orderings with reduced cancellation, and a numerical bin-mean
spectrum in eV. The check integrates the production spectrum with 0.05 eV
bins spanning at least 50 eV on either side of every row root.

The area gate is relative error $5\times10^{-4}$ per family and component.
For the minimum half-window, the scaled detuning
$x=|1-p_f\cdot n/E_f|T\,50\,\mathrm{eV}/(2\hbar)$ is larger than 2,800.
The two omitted sinc tails are bounded by $2/(\pi x)$ of the full area
using $\sin^2 x\leq1$. This is below $2.3\times10^{-4}$ and leaves margin
for the tabulated couplings and bin integration. The measured residual is
negative for all 18 comparisons, consistent with the omitted tails.

| Material | Orbit | Root range (eV) | Reference CXR | Production CXR | Maximum relative error across CXR, PXR, CB |
| --- | --- | ---: | ---: | ---: | ---: |
| HOPG | (102) | 1564.321–1582.290 | 1.64570159e−7 | 1.64554898e−7 | 9.34e−5 |
| HOPG | (112) | 1512.125–1547.065 | 9.99650268e−7 | 9.99567936e−7 | 8.30e−5 |
| HOPG | (101) | 772.565–781.429 | 1.53284435e−6 | 1.53269190e−6 | 1.01e−4 |
| h-BN | (102) | 1577.084–1594.887 | 5.38037284e−7 | 5.37987322e−7 | 9.35e−5 |
| h-BN | (112) | 1526.435–1561.093 | 5.96160449e−7 | 5.96111400e−7 | 8.32e−5 |
| h-BN | (101) | 779.336–788.123 | 1.91283649e−7 | 1.91264669e−7 | 1.01e−4 |

Yields are in photons per electron per steradian. Reproduce the table and
the separate PXR and CB yields with
`pixi run --locked python checks/nonbasal_single_flight_1486.py`.
The check is an independent evaluation of the spinless kinematic intensity
at this geometry. Measured spectra, material-coupling accuracy, escape in
the real medium, and texture-averaged transported yields require separate
evidence.

## External spectra and the HOPG default

The graphite panels in Shi et al., Supplementary Fig. 3, are calculations
at 10, 30 and 300 keV around a basal peak. Their peak ordering provides a
qualitative check in that window. They do not supply separate integrated
(101), (102) or (112) areas.

[Zhai et al. (2025), Fig. 1c](https://doi.org/10.1038/s41467-025-66063-6),
measured 1 mm HOPG. In the [deposited experimental table](https://researchdata.ntu.edu.sg/api/access/datafile/287286),
the energy columns give the ranges below. The last column uses half the
energy at maximum detected intensity as a locator for the axial (101)
band. With the beam along the $c$ axis, the classical energy is proportional
to $l$ at fixed detector direction. Recoil splits and slightly shifts the
non-basal band. The last column is a kinematic estimate, not a fitted peak.

| Electron energy (keV) | Deposited bin-center range (eV) | Half of detected basal peak energy (eV) |
| ---: | ---: | ---: |
| 17.5 | 621–918 | 409 |
| 20 | 685–968 | 432 |
| 22.5 | 715–1017 | 454 |
| 25 | 734–1077 | 479 |

The deposit starts 211–261 eV above these locators. It gives no (101)
upper limit. The instrument was configured for 0–10 keV at 119° with a
16.6° polar acceptance (Supplementary §S3), making the original unsliced
acquisitions a candidate if the detector response and background around
0.4–0.5 keV can be established. Within the basal band, the measured
spectrum combines continuum and unresolved line contributions. Separating
(102) and (112) would require a detector-folded comparison and a background
estimate.
[Pramanik et al. (2026), Fig. 2](https://arxiv.org/abs/2610.33774) measured
tilted graphite and h-BN thin films at a 119° detector angle. The reported
peak intensities constrain the orientation response of the selected peak.
The full spectra from this geometry would be candidates for a non-basal
comparison if they cover the predicted bands with calibrated sensitivity.

[Adishev et al. (2003), Fig. 2](https://doi.org/10.1134/1.1553517) provides a
forward-angle spectrum from mosaic pyrolytic graphite at 5.7 MeV and 27°.
The reported peak near 8 keV is (002). The detector threshold is 4 keV and
the energy resolution is about 1 keV. At oblique incidence the (101)
energy depends on crystallite roll through the in-plane component of
$\mathbf v\cdot\mathbf g$, so half the (002) energy cannot identify a
non-basal feature in this geometry. The paper assigns no non-basal area
or uncertainty. A comparison would need the texture, energy response,
acceptance and background, including diffraction of real photons near
the Bragg condition.

Keep basal-only as the HOPG default for existing workflows and retain
[full-fiber scoring as an explicit option](../../research/physics/fiber-production-1480.md)
for broadband and forward-angle studies. The
[Phase I transport comparison](../../research/physics/fiber-nonbasal-cxr-1480.md)
found a basal fraction near 0.05 at 20° and 0.16 at 45° and 135° in the
30 keV, 15° tilt scenes. These model results rule out assuming that
agreement in the basal peak window also constrains the integrated yield.
Revisit the default when a sample with characterized texture has a
wide-band, detector-calibrated spectrum or a useful upper limit through
a separated non-basal band. Compare both reflection domains at the
measured geometry with matched CBS continuum subtraction and carry the
background and detector uncertainties into the line-area comparison.
