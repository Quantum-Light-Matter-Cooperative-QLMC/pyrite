# Channeling detector components against measured GaAs shapes

Validation: `cr-channeling-detector-components`.

Fresh-context verifier, 2026-12-22, source reviewed at `04a2b9511`. The expected geometry, wedge average and $\chi^2$ were written down before the check body was read. The source paper's text (Secs. 6 and 7.2, Table 2) was read directly. Scientific verdict: **rederived** for the two same-element characteristic shapes, with corrections needed in the ledger text. Human sign-off is separate.

## Source, quantity and assumptions

Nüchter & Sigle, *Philos. Mag. A* **71**, 165 (1995), Fig. 6 (a)–(d), give Ga and As K/L intensity ratios against beam tilt on the GaAs (400) systematic row. The conditions are 400 keV, 300 K, a Ge detector at 155° and a wedge of 0–303 nm. The digitized points are those of [the zone-kernel comparison](cr-zone-incoherent-flux-weight.md). This claim uses the same data, so the two rows are not independent evidence. What it adds is the production path: handoff, native transport, relaxation, line shapes and photon escape.

The predicted quantity is the wedge-averaged line yield, in photons per steradian per electron. Its ratios are dimensionless. The case assumes plane-wave incidence, one systematic row and no detector response.

## Independent derivation

**Tilt.** For kinetic energy $T$,

$$
k_0=\frac{\sqrt{T(T+2mc^2)}}{\hbar c}=382.20\ \text{Å}^{-1},
\qquad
g_{400}=\frac{8\pi}{a}=4.4457\ \text{Å}^{-1},
\qquad
\sin\theta=\frac{\xi g_{400}}{k_0},
$$

so $\xi=1$ is a tilt of $0.6665^\circ$ and the Bragg position is $\xi=1/2$. A unit beam with component $\sin\theta$ on the plane normal and an angle $\alpha=8^\circ$ from $[100]$ within the plane has a component $\cos\theta\cos\alpha$ along the slab normal.

**Plane equivalence.** The cyclic permutation $(x,y,z)\to(y,z,x)$ is a proper threefold rotation about $[111]$. It belongs to the zincblende point group and maps each sublattice to itself. The (010) and (100) rows are therefore equivalent, including the Ga and As assignment. Each (200) atomic plane is a mirror plane of the planar-averaged density, so yields are even in $\xi$. The paper states the same symmetry for (400).

**Wedge.** A uniformly illuminated wedge weights thickness uniformly, with $N_c(t)$ the yield accumulated through thickness $t$:

$$
Y_c=\frac1T\int_0^T N_c(t)\,dt\simeq\sum_j\frac{w_j}{2}N_c(t_j),
\qquad t_j=\frac T2(1+x_j),
$$

with $x_j,w_j$ the Gauss–Legendre nodes and weights.

**Measured ratio.** Cross section, fluorescence yield, solid angle and detector efficiency enter as constants $C_c$, and

$$
M(\xi)=\frac{C_K Y_K^{\rm on}(\xi)}{C_L Y_L^{\rm on}(\xi)}
=\left[\frac{C_K Y_K^{\rm off}(0)}{C_L Y_L^{\rm off}(0)}\right]
\frac{R_K(\xi)}{R_L(\xi)},
\qquad R_c(\xi)=\frac{Y_c^{\rm on}(\xi)}{Y_c^{\rm off}(0)}.
$$

The bracket does not depend on $\xi$, so the fitted scale absorbs it. The double ratio is a legitimate stand-in for the measured shape. It also follows that

$$
\boxed{\chi^2\text{ does not depend on the channeling-off arm.}}
$$

The comparison tests the tilt shape of the channeling-on ratio. It does not test the absolute on/off enhancement, which the experiment did not measure.

Escape sits inside $N_c$, so it is not cancelled exactly. Its smooth part is the same function of $\xi$ to better than $4\times10^{-4}$. The runner's Kossel term is an exception, measured below.

**Fit.** With $u_i=\sigma_i^{-2}$, model $f_i$ and data $r_i$,

$$
s=\frac{\sum u_i f_i r_i}{\sum u_i f_i^2},
\qquad
\chi^2=\sum_i u_i(r_i-sf_i)^2 ,
$$

with $n-1$ degrees of freedom. The null is $f_i=1$.

## Comparison with the implementation

| Term | Implementation | Result |
| --- | --- | --- |
| Tilt per $\xi$ | `beam_tilt_deg` | matches |
| Beam in crystal | `beam_in_crystal`, seven built cases | in-plane angle 8.000°; $\lvert k_y\rvert/g_{400}=\lvert\xi\rvert$ to $10^{-14}$; positive $\xi$ gives a negative $y$ component, harmless by symmetry |
| Wedge | `wedge_nodes`, `on_off_ratios` | matches; quadrature error below |
| Double ratio | `compare` | matches |
| Fit | `shape_chi2` | matches; divides by $n$, not $n-1$ |

## Numerical checks

**Statistic.** Recomputed from the record's curves and the measured points with separate code:

| Ratio | $\chi^2/n$ | $\chi^2/(n-1)$ | Flat $\chi^2/n$ |
| --- | --- | --- | --- |
| Ga-K/Ga-L | 0.434 | 0.451 | 2.070 |
| As-K/As-L | 0.889 | 0.925 | 3.913 |
| Ga-K/As-L | 8.949 | 9.307 | 6.095 |
| Ga-K/As-K | 10.088 | 10.509 | 19.821 |
| Ga-K/Ga-L, whole-family window | 2.151 | 2.237 | 2.070 |

Multiplying each line by a random constant changes no $\chi^2$, as derived. For Ga-K/As-L the model is worse than no channeling at all. The model minima of the same-element curves are at $\xi=0.5625$. The lowest measured points are at $\xi=0.60$ in both panels.

**Runner.** Four thicknesses and 200 histories were rerun at $\xi=0$, 0.3125, 0.5625 and 1.5. The yields reproduce the record to within $3\times10^{-4}$. Runs at $-0.3125$ and $-0.5625$ agree with the positive tilts to within $3\times10^{-4}$, so the pass does not depend on the entry sign.

**Off arm.** All 29 tilts were run without the zone, with 20 histories. Ga-K, Ga-L and As-L move by at most $4\times10^{-4}$. As-K falls by 1.4% at $\xi=1.6875$ and rises by 1.1% at $\xi=1.75$. At $\xi=1.5$ the change is a narrow dispersive feature near 10.6 keV, which fits the runner's two-beam Kossel term; that term was not switched off to confirm it. The off-arm step of 2.5% between the last two tilts accounts for most of the 2.8% As-K step in the record. Dividing by the off arm at the same tilt changes As-K/As-L from 0.889 to 0.857 and leaves Ga-K/Ga-L at 0.434. The approximation leaves both verdicts unchanged. The corrected `on_off_ratios` docstring gives the As-K excursion separately.

**Wedge order.** Against a fine integral of zone-kernel cumulative yields, Gauss–Legendre orders 3, 4 and 6 are within 0.9%, 0.8% and 0.7% for every tilt and line. The measured error bars are 3–4%.

**Overflow.** The zone solve gives these unresolved-overflow shares at the full 303 nm:

| Basis | Lowest tilt | Highest tilt |
| --- | --- | --- |
| 8 | 12.6% | 21.4% |
| 16 | 3.4% | 5.7% |

At basis 8 the share is 1–2% at 21 nm and 4–9% at 100 nm. The runner warns only above 10%, so a range read from its warnings has an artificial lower end.

Three treatments of the overflow electrons were compared in the zone-kernel model at basis 8:

| Treatment | Ga-K/Ga-L | As-K/As-L | Ga-K/As-L | Ga-K/As-K |
| --- | --- | --- | --- | --- |
| emit uniformly (as handed off) | 0.437 | 0.805 | 10.2 | 12.1 |
| stay in the channeled density | 0.465 | 0.840 | 12.6 | 15.3 |
| removed and renormalized | 0.462 | 0.837 | 12.4 | 15.0 |

At basis 16 the uniform treatment gives the same values. The passes and the failures are both insensitive to the overflow.

## The Ga L window

The first comparison integrated 1060–1180 eV and failed at 2.15. The window was then narrowed to Ga Lα (1075–1107 eV), which passes at 0.43. This is a choice made after seeing a failure, so it needs a reason that does not come from the fit.

**Cause.** As Lℓ (1120 eV) and Lη (1155 eV) do lie in the wide band, but the overlap alone does not explain the failure. The size of the overlap does. The model's wide band is 28% As emission, and that comes from the EADL branching:

| As branch ratio | EADL (production) | xraylib | xraydb |
| --- | --- | --- | --- |
| Lℓ/Lα | 0.379 | 0.047 | 0.055 |
| Lη/Lβ$_1$ | 0.353 | 0.042 | 0.061 |

EADL is about eight times xraylib and seven times xraydb for As Lℓ. The same defect is already recorded for 3d metals in [the characteristic-radiation write-up](../radiation-physics/characteristic-radiation.md); it extends to Ga (0.584 against 0.052) and As. With the shell radiative yields kept and the branches replaced by xraylib or xraydb values, the As share of the band is 3.9% or 4.9%.

**Consequence.** Mixing the recorded As-L curve into Ga-L gives

| As share of the measured "Ga L" | 0 | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.28 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ga-K/Ga-L $\chi^2/n$ | 0.43 | 0.54 | 0.74 | 1.02 | 1.38 | 1.82 | 2.11 |

At the tabulated 4–5% the whole family passes with about 0.54. The pass therefore does not depend on the narrow window. It depends on excluding a known branching error, and the criterion holds up to an As share of about 0.21.

**What the experiment recorded.** A Ge detector cannot separate Ga Lα, Ga Lβ$_1$, As Lℓ and As Lη, so the measured "Ga L" is at least the whole family. The As Lα,β peak is only about 0.2 keV higher and partly overlaps it. The paper does not say how the peaks were separated. A residual of the As main peak above roughly 15% of the Ga L intensity would, on top of Lℓ and Lη, break the agreement. This is an unquantified assumption.

The narrow window is a reasonable proxy for Ga L$_3$ emission. It is not a model of the measured peak. The ledger records both the window change and the branching discrepancy.

## Status

The `anchored` status can be supported if it is limited to the two same-element shapes. A slow regression test runs the unmodified runner against measured points with a criterion fixed in #1178, and the flat null fails it. The status does not cover:

- the on/off magnitude, which no measurement constrains;
- how the flux is shared between the sublattices, since both cross-element ratios fail;
- the accuracy of an unadmitted case, which has no error budget;
- PXR/CBS, zone PXR/DCR and bremsstrahlung, which have no measured comparison.

## What planar admission would require

The GaAs comparison runs with `admission="accept-inaccurate"`. The runner records it as `unadmitted` and assigns no error budget. The fitted scale removes the absolute yield, so even perfect agreement in both shapes would leave the error in the line source undetermined.

The [planar reference](cr-planar-fiber-unraveling.md) underlies the error budget in `quantum/_planar_envelope.py`. The existing Si entry bounds the relative error of a band-integrated forward line source. Its bound cannot be transferred to GaAs or interpreted as an uncertainty on characteristic K/L ratios at 155°.

To qualify this case under the same rule, a paired-arm comparison would have to establish the forward line-source bound and joint confidence for 400 keV plane-wave electrons near GaAs (010) at 293.15 K, with the resolved dechanneling margin, basis size 8, 16 Bloch cells and a 10 Å step. Each distinct absolute incidence angle needs its own entry. Thickness coverage must include the quadrature nodes used in the regression (order 3) and the [recorded scan](../check-records/planar-zone/gaas400-detector-on-off-1198.json) (order 4). Evidence at isolated nodes cannot establish a bound over the entire 0–303 nm wedge. Maintainers would then review the evidence for inclusion in the table.

## Documented absences

The absence statements hold for the search that was made, and that search covered MeV–GeV candidates. The anchor that succeeded is a transmission-electron-microscope experiment, and the same literature has coherent-bremsstrahlung measurements: Spence, Reese, Yamamoto & Kurizki, *Philos. Mag. B* **48**, L39 (1983), and Reese, Spence & Yamamoto, *Philos. Mag. A* **49**, 697 (1984), "Coherent bremsstrahlung from kilovolt electrons in zone axis orientations". They were found by title only and were not read. They may contain no on/off comparison, but they bear on the native `spec` component and lie inside the energy limit, so the row should name them as unassessed.
