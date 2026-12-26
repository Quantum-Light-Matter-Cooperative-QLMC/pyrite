# Band energy of one crossing of a lossless disk

Validation: `cherenkov-disk-feedback`

For one prescribed electron, the energy radiated into **all** channels
combined at 1.5–3 eV is at most 4.60 eV under the following assumptions.
Lengths, including the clock $\tau=ct$, are in µm. The nonmagnetic disk
has thickness $d=1$, vacuum outside, and a homogeneous real scalar index
$n_0=1.45\le n\le N=1.47$ constant across the requested band. The path crosses
once in increasing $z$, stays at least $a=1.75$ from the rim in the disk and
continues on two straight constant-speed vacuum legs. Everywhere the unit
tangent has transverse component of magnitude at most $t=0.40$, and
$b=1.37\le c/v\le b_+=1.52$. Put $L=(1-t^2)^{-1/2}$, so $ds/dz\le L$
for arc length $s$. The maximum slope $p=tL$ is less than one.

This is an upper bound on energy removed into the radiation field.
A narrow resonance can redistribute that energy. The bound gives neither
a pointwise spectral ceiling nor a detector accuracy estimate. It does
not apply to a dispersive silica table.

## A local quadratic form

Use Poynting balance {cite:p}`jackson1999classical` (§6.7) and the full
weighted Maxwell evolution of {cite:t}`denittis2018` (arXiv version,
Eqs. 3.8–3.12, including the unrestricted auxiliary operator).
Write $M$ for the self-adjoint generator in the $\tau$ coordinate,
$F$ for a compact current packet with the inverse material
weight and clock conversion included, and use the field energy for the
squared norm. Evolving the driven field back to a common time gives,
up to sign, $X=\int e^{iM\tau}F(\tau)\,d\tau$. For a real time filter
$g$ with transform $G(k)=\int g(\tau)e^{ik\tau}\,d\tau$, convolution of
$F$ with $g$ changes $X$ to $G(M)X$. If $\lvert G\rvert\ge1$ on both
signs of the band $k=E/(\hbar c)$, the spectral theorem gives

$$
\|P_{\rm band}X\|^2\le\|G(M)X\|^2
=\iint\left\langle (g*F)(u),e^{iM(v-u)}(g*F)(v)\right\rangle\,du\,dv .
$$

Keep the full real-field evolution in the integral. Projecting out the
static subspace first could destroy locality. The filters below have
$G(0)=0$, so static fields left by turning a packet on and off contribute
zero. Both frequency signs together give the physical energy, already
counted once in the positive-frequency film formulas.

The local energy density bounds the Poynting flux magnitude divided by
$c$ since $n\ge1$. Integrating over a shrinking light cone gives finite
propagation speed at most one in these coordinates. For media differing
only on a set $D$, the difference field can first be generated when a
signal reaches $D$, then must travel back to the second source point to
affect this quadratic form. Thus the filtered energy agrees exactly in
the two media if every pair of current events satisfies

$$
\lvert\tau_1-\tau_2\rvert+T
<\operatorname{dist}(\mathbf r_1,D)+\operatorname{dist}(\mathbf r_2,D),
$$

where $T$ is the support length of $g$. The extra $T$ allows both
convolutions. One may first smooth the sources in space within each
medium and omit arbitrarily short pieces at the interfaces. The strict
margins survive. In the comparison geometries the filtered overlaps
converge in energy norm by the integrable envelopes below (a translation
within a layer only shifts the phase or the sampled profile). Applying
the same equality to differences gives the disk limit for a line current.

## Packet geometry

Take the interior as one packet. On each exterior leg let $s$ here start
at its face and increase outwards. Set $r=1.7$ and $s_j=1.15r^j$.
Use weight one up to $s_0$, falling linearly to zero at $s_1=1.955$,
for the near packet. Add a continuous triangular hat on each triple
$(s_j,s_{j+1},s_{j+2})$, rising from zero to one then falling to zero.
These weights sum to one.

- For the interior compare with an infinite film using $T=1.8$.
  The maximum clock difference plus $T$ is $b_+Ld+1.8<3.459<2a$.
- Compare each near packet with the film using $T=0.78$. A point on
  the leg has radial clearance at least $a-ts>0$ and axial distance
  at least $s/L$ from the missing film. Distance to a set is 1-Lipschitz
  along a unit-speed curve. Extending the arc between two points to
  the packet endpoints therefore increases the clock difference faster
  than the sum of distances can grow, since $c/v>1$. At the endpoints
  $b_+s_1+0.78=3.7516<3.786<a+\sqrt{(a-ts_1)^2+(s_1/L)^2}$.
- For each hat compare with vacuum using $T=0.78$. The distance to
  the disk is at least $s/L$. Again the two ends give the worst pair.
  At the first hat $b_+(s_2-s_0)+0.78<4.084$ while
  $(s_2+s_0)/L>4.100$. Both lengths scale by $r^j$ while $T$ stays fixed.

There is no assumption about return times between different packets.
Use the triangle inequality on the **band amplitudes** for their sum.

## Filters and moments

Inside $\lvert\tau\rvert\le T/2$ take $g=(2/T)\sum_{j=1}^m a_j\cos(2\pi j\tau/T)$,
zero outside. For the interior take the coefficients
$(0.31,0.97,1.03,1.09,0.53,-0.19)$ and for all exterior packets
$(1.1,1.1)$. Both filters vanish at their endpoints.
With $\operatorname{sinc}(x)=\sin(x)/x$ continued at zero,

$$
G(k)=\sum_{j=1}^m a_j\left[
\operatorname{sinc}(kT/2-j\pi)+\operatorname{sinc}(kT/2+j\pi)\right].
$$

The filter regression samples $x=kT/(2\pi)=ET/(hc)$ at intervals
of 0.01 over $[2.17,4.36]$ and $[0.94,1.89]$ respectively. These
intervals enclose 1.5–3 eV for each $T$. Both minima exceed 1.01
on the grid. To reproduce with rational arithmetic, write each
$x\pm j=m+u$ with integer $m$ and $\lvert u\rvert\le1/2$ and use
$\operatorname{sinc}(\pi(m+u))=(-1)^m u\operatorname{sinc}(\pi u)/(m+u)$
away from zero. In the reduced sinc take $\pi=3.14159265$ and sum
$\sum_{\ell=0}^{6}(-1)^\ell(\pi u)^{2\ell}/(2\ell+1)!$. The next
term bounds the remainder. With $\lvert\operatorname{sinc}'\rvert\le1/2$
the combined error in $G$ is below $10^{-6}$. Integrating the second
derivative of the cosine representation of sinc gives
$\lvert d^2G/dx^2\rvert\le(2\pi^2/3)\sum_j\lvert a_j\rvert$.
Multiplying by $0.01^2/8$ bounds linear interpolation error by
0.001. Thus both transforms exceed one throughout both signs of the band.

Write $M_p=\int_0^\infty k^p G(k)^2\,dk$. Parseval for the compact
primitive, filter and derivative gives

$$
M_p=\frac{2\pi}{T}\sum_j a_j^2(2\pi j/T)^p,\qquad p=-2,0,2 .
$$

Use the interior moments $A=M_0<12.58$, $B=M_2<1733$ and exterior
moments $H=M_0<19.50$, $C=M_{-2}<0.18777$. Cauchy–Schwarz gives
$M_1\le\sqrt{AB}$ for the interior and $M_{-1}\le\sqrt{HC}$ outside.

## Interior energy

Set $P=\alpha\hbar c<0.00730\times0.19733$ eV µm and
$V=\sqrt{N^2-1}$. From the [film calculation](cherenkov-film-feedback.md)
the vacuum channels carry $P\|k\mathbf I\|^2/(4\pi^2)$ per $dk\,d\Omega$
before filtering, where $\mathbf I$ contains both polarization overlaps.
For transverse direction cosine $u$, each internal reciprocal field has
summed plane-wave amplitude at most one. Its normal component is at most
$u/n$ for TM and zero for TE. Apply Cauchy–Schwarz in $z$ to each
overlap before averaging over the propagation azimuth $\phi$. This
removes the common phase at each point. The TE and TM transverse
projections use orthogonal components of the local slope, giving at
most $p^2$ in the sum of squares. The cross term between the normal
and transverse TM fields averages to zero. Indeed, their coefficients
depend only on $u,k,z$, while the slope projected onto the propagation
azimuth changes sign at $\phi+\pi$. Thus
$\langle\|\mathbf I\|^2\rangle_\phi\le d^2(u^2/n_0^2+p^2)$.
The full-sphere mean of $u^2$ is $2/3$.

For each [guided branch](cherenkov-guided-spectrum.md) use
$P k\langle\lvert L_m\rvert^2\rangle_\phi/I_m$ per $dk$, with the
azimuthal mean, overlap $L_m$ and profile norm $I_m$ defined there.
For profile $f$, transverse propagation constant $\kappa$ and normal
wave number $h$, the core norm is $\int f^2\,dz$ for TE and
$n^{-2}\int f^2\,dz$ for TM. Dropping the positive exterior norm and
applying Cauchy–Schwarz gives

$$
\frac{\langle\lvert L_{m,\rm TE}\rvert^2\rangle_\phi}{I_{m,\rm TE}}
\le dp^2/2,\qquad
\frac{\lvert L_{m,\rm TM}\rvert^2}{I_{m,\rm TM}}
\le d\frac{\int[p^2(f')^2+\kappa^2 f^2]\,dz}{k^2 n^2\int f^2\,dz}
\le d .
$$

Here the integrals span the core. The squared TE projection averages
to half the squared slope. The normal TM field is real and the
tangential field imaginary after removing the common phase, so their
moduli add in quadrature. Use $p<1$, $f''=-h^2 f$, $[ff']\le0$ from
the decaying boundary conditions, and $h^2+\kappa^2=n^2k^2$.
With at most $1+kdV/\pi$ modes per polarization, integrating the two
channel families against $G^2$ gives

$$
U_{\rm in}\le P\left[
\frac{d^2 B}{\pi}\left(\frac{2}{3n_0^2}+p^2\right)
+d(1+p^2/2)\left(\sqrt{AB}+\frac{dV}{\pi}B\right)
\right]<1.575\ {\rm eV}.
$$

## One near packet

Write $x$ for the direction cosine of a vacuum wave relative to the
electron velocity, with the phase proportional to $c/v-x$.
Integration by parts on the weight (one endpoint plus a ramp of total
variation one) bounds $\|k\mathbf I\|$ by
$2\sqrt{1-x^2}/(b-x)$ for one plane wave. Combine the direct wave with
the reflected and transmitted waves. The latter pair has combined
squared norm at most that of the opposite-normal incident wave, by
lossless flux conservation in identical exterior media. Bounding the
square of the sum by twice the sum of squares then integrates both
directions over one sphere. The vacuum contribution is at most

$$
U_{\rm near,rad}\le \frac{8PH}{\pi}
\left[b\ln\left(\frac{b+1}{b-1}\right)-2\right],
$$

where the bracket is the mean of $(1-x^2)/(b-x)^2$ on $[-1,1]$.

For a guided wave put $y=\kappa/k\in(1,n)$ and
$q=k\sqrt{y^2-1}$, the exterior decay constant. Denote the transverse
tangent magnitude on the leg by $\rho\le t$ and its component along
the mode by $w=\rho\cos\phi$, choosing the azimuthal origin along the
transverse tangent. Write the exterior exponential as $e^{-\lambda s}$.
The decay is $q\sqrt{1-\rho^2}$ and the phase slope on either leg
has magnitude $k(c/v-yw)$. Since $b-Nt>0$,

$$
\frac{\lvert\lambda\rvert^2}{k^2}
\ge (1-\rho^2)(y^2-1)+(b-yw)^2\ge(b-w)^2 .
$$

The middle expression increases with $y\ge1$, since half its derivative
is $(1-\rho^2+w^2)y-bw\ge1-t^2-bt>0$. Use $D=b-t$ for a uniform lower
bound on $\lvert\lambda\rvert/k$. For its inverse square keep the
azimuthal average. Differentiating the mean of $1/(b-\rho\cos\phi)$,
equal to $1/\sqrt{b^2-\rho^2}$ by the tangent half-angle substitution,
gives

$$
\left\langle k^2/\lvert\lambda\rvert^2\right\rangle_\phi
\le \frac{b}{(b^2-\rho^2)^{3/2}}\le W=\frac{b}{(b^2-t^2)^{3/2}} .
$$

The integral of the exponential against the near weight with
$\Delta=s_1-s_0$ is

$$
\frac{1}{\lambda}\left(1-\frac{e^{-\lambda s_0}-e^{-\lambda s_1}}
{\Delta\lambda}\right).
$$

The bracket has modulus at most $\min(2,1+R/k)$, $R=2/(\Delta D)$,
since the quotient is also a ramp average of the exponential.
TE contributes a projection at most $t$. For TM let $f_b$ be the
boundary value of the unit-amplitude sinusoid in the core.
Continuity of the weighted derivative gives $\lvert f'_b\rvert=n^2q\lvert f_b\rvert$
on the interior side. Thus $f_b^2=h^2/(h^2+n^4q^2)$ by the sinusoid
identity. The exterior TM normal and tangential fields are in quadrature.
Their squared projection at the face satisfies

$$
f_b^2[y^2(1-\rho^2)+(y^2-1)w^2]\le f_b^2 y^2\le1 ,
$$

using $h^2\le n^4 k^2$. The core integrals give $I_m\ge d/2$ for TE
and $I_m\ge d/(2N^2)$ for TM since $(-1)^m\sin(hd)>0$.
Using the cap 2 for the constant in the mode count and $1+R/k$
for its term linear in $k$ yields

$$
U_{\rm near,guided}\le
\frac{2P(t^2+N^2)W}{d}
\left[4\sqrt{HC}+\frac{dV}{\pi}(\sqrt H+R\sqrt C)^2\right].
$$

Together these give $U_{\rm near}<0.114$ eV on each leg.

## Infinite legs and coherent sum

The distributional second derivative of hat $j$ has total variation
$Q r^{-j}$ with $Q=2[(s_1-s_0)^{-1}+(s_2-s_1)^{-1}]$.
Two integrations by parts give
$\|k\mathbf I\|\le Qr^{-j}\sqrt{1-x^2}/[k(b-x)^2]$.
The mean of $(1-x^2)/(b-x)^4$ on $[-1,1]$ is $2/[3(b^2-1)^2]$.
Consequently the series converges absolutely in the band energy norm,

$$
\sum_{j\ge0}\sqrt{U_j}
\le\frac{Q}{1-1/r}\sqrt{\frac{2P C}{3\pi(b^2-1)^2}}
<0.083\ \sqrt{\rm eV}.
$$

The partial sums taper the current to zero over progressively longer
distances. This limit keeps the semi-infinite straight legs without a
sudden stop at a distant artificial endpoint. Restoring both legs gives

$$
U_{\rm disk}
\le\left[\sqrt{1.575}+2(\sqrt{0.114}+0.083)\right]^2\,{\rm eV}
<4.40\,{\rm eV}<4.60\,{\rm eV}.
$$

Each term in the energy estimates has units of $P$ divided by length.
Signs of the electron charge and of the exterior phase do not affect
the inequalities. At normal incidence all TE terms vanish if evaluated
with $t=0$. Restricting to a sub-band preserves the bound, which need
not vanish with bandwidth since the filters stay fixed.

## Independent enclosure for the wider crossing angles

A second derivation uses different packet lengths and a weaker estimate
for the exterior phase. Set $s_j=1.14(1.7)^j$ in µm. Keep the exterior
filter and take $T=1.82$ with coefficients
$(0.345,0.951,1.012,1.064,0.658)$ inside. The three return margins
$2a-b_+Ld-T$, $a+\sqrt{a^2-2ats_1+s_1^2}-b_+s_1-0.78$ and
$(s_0+s_2)/L-b_+(s_2-s_0)-0.78$ exceed 0.021, 0.050 and 0.009 µm.
On a grid in $k$ from 7.60 to 15.21 in steps of 0.001 inverse µm,
the sinc sums exceed 1.006 inside and 1.024 outside. The same reduced
sinc series bounds the node errors by $10^{-6}$, and the derivative
bound $(T/2)\sum_j\lvert a_j\rvert$ costs less than 0.002 between nodes.
Parseval gives $A<12.472$, $B<1723.662$, $H<19.494$ and $C<0.187764$.

Put $\eta=p^2/2$ and $Y=2/(3n_0^2)$. At fixed depth, the mean squared
TE projection is at most $\eta$. Either TM plane wave gives at most
$u^2/n^2+\eta(1-u^2/n^2)$ after azimuthal averaging. Convexity preserves
this bound for their sum since the absolute amplitudes sum to at most
one. For guided TM, averaging after Cauchy–Schwarz in depth gives the
factor $(\kappa^2+\eta h^2)/(n^2k^2)\le1$ after using the core norm.
This tightens the propagating part of the interior estimate to give

$$
U_{\rm in}\le P\left[\frac{d^2 B}{\pi}(Y+(2-Y)\eta)
+d(1+\eta)\left(\sqrt{AB}+\frac{dV}{\pi}B\right)\right]<1.542\,\mathrm{eV}.
$$

On each exterior leg drop the decay term in $\lvert\lambda\rvert^2$.
Averaging $(b-y\rho\cos\phi)^{-2}$ gives
$b/(b^2-y^2\rho^2)^{3/2}$. The guided estimate therefore still holds
with $D=b-Nt=0.782$ and $W=b/(b^2-N^2t^2)^{3/2}<0.72309$. Evaluating
these expressions gives less than 0.09287 eV guided and 0.03893 eV
propagating per near leg. Each sum of hat norms is below
$0.084\,\sqrt{\mathrm{eV}}$. Even with arbitrary relative phases,

$$
U_{\rm disk}\le
[\sqrt{1.542}+2(\sqrt{0.132}+0.084)]^2\,\mathrm{eV}<4.565\,\mathrm{eV}.
$$

## Comparison with the implementation

`_require_constant_disk` checks explicit losslessness and equal real
permittivity at every interpolation knot spanning the requested band,
including its brackets. For the proof extend that constant to all
frequencies in an **auxiliary** disk and film. Linear time-independent
Maxwell equations with a prescribed current decouple by frequency.
The outgoing in-band solution therefore agrees with the original one.
The filtered energies outside that band belong only to this auxiliary
problem. No constancy or loss estimate for a physical material beyond
the requested band follows.

`_lossless_disk_bound_eV` checks the thickness in mm and uses
$10^7$ Å per mm, so 17500 Å is the required clearance. Convexity of
the allowed cylinder makes the endpoint checks sufficient for each
linear segment. `_crossing` supplies the single continuous primary
path. After converting keV to eV the code uses
$c/v=[1-(1+K/(m_ec^2))^{-2}]^{-1/2}$ at the extremal kinetic energies
$K$. The monotone row interpolation and constant exterior speeds then
obey the same bounds. The code supplies 4.60 eV once to
`_joint_energy_bound_eV`, with zero additional face terms.

For the normal 230 to 229.5 keV path of
`test_only_explicit_nondispersive_control`, the inverse speeds are
approximately 1.38087 and 1.38171. The continuous loss is 500 eV, so the
1% cut allows 5 eV. The expected return of 4.60 eV at either endpoint
index agrees with the upward rounding above. At 175 to 174.5 keV the
inverse speeds are approximately 1.49885 and 1.50021, above both
endpoint indices. The same bound holds below the bulk threshold,
including the radiation from the interfaces. The packet regression
reconstructs all three margins and the sum from the rounded moments.
The first enclosure gives 4.39434 eV after rounding the three
components upwards. The independent enclosure also lies below the
4.60 eV passed to the screen. No measured yield or hardware parity
enters the comparison.

**Verdict** — rederived for the stated disk, crossing and band.

## Six crossings at constant index

Job 25654 ran `--constant-disk` for primaries 1–6 at revision
`b13cc0dc7a03` on the lab CPU partition. Use the same seed-11 electron
paths, 2 µm radius disk, 1 µm thickness, rectangular windows and solver
settings as the [bent disk study](cherenkov-bent-disk.md#six-transported-crossings).
Both solvers now use the synthetic lossless index 1.46 throughout
1.5–3 eV. The analytic screen checks the path and optical input before
either solver runs. Replay the six complete logs in primary order.

```bash
pixi run --locked python -m checks.cherenkov_rectangle_692 \
  --constant-logs slurm-25654_[1-6].out
```

The two hemisphere integrals together gave 0.006905–0.006932 eV per
passage at 33 energy points. The independent 4.60 eV ceiling was at most
0.948% of the corresponding continuous loss. Only the ceiling enters
the feedback screen. The difference between the estimate and the ceiling
leaves room for unresolved spectral structure.

Compare the propagating joint prediction with the signed Maxwell window
flux on each identical path. The two yield columns below are in millionths
of a photon per incident electron. Each uncertainty is the standard error
across six histories, with differences paired before averaging. The last
column divides the mean difference by the disk mean.

| Distance beyond exit | Disk mean ± SEM | Joint minus disk ± SEM | Relative difference |
|---|---:|---:|---:|
| 1 µm | 998.12 ± 11.35 | −0.602 ± 0.186 | −0.060% |
| 2 µm | 752.63 ± 2.45 | −2.447 ± 0.016 | −0.325% |

All six integrated window comparisons stayed within 0.331%. The largest
sampled spectral difference was −2.106% on primary 5 at 1.875 eV on the
farther plane. Changing from 17 to 33 energies moved the mean band
comparisons by less than 0.024 percentage points and the disk energy
estimates by less than 0.0071%. At the 17 shared energies the combined
solver refinement changed individual window spectra by less than 0.030%
and integrated window yields by less than 0.0010%. The extra controls
on primary 4 isolated the largest spectral shift to the transverse cutoff.

These six paths meet the 5% study target. The energy argument does not
bound the error of the propagating approximation for other paths or
apertures. Applying the constant-index ceiling to the earlier dispersive
silica calculation would require a separate proof.

## Index endpoints on six further crossings

Job 25660 used revision `fdd31c44b844` and seed 29. The two index
settings use identical midpoint positions, directions, lengths and
kinetic endpoints. Each log includes these arrays for comparison
against regenerated rows before replay. The six paths have 3–5 rows
and a largest transverse direction cosine magnitude of 0.03593 or
less. They sample only part of the original 0.07 feedback limit.

Use the same geometry, energy grid and controls as job 25654. Add
`--endpoint 1.45` or `--endpoint 1.47` to `--constant-disk PRIMARY`
for primaries 1–6. Replay each group in numerical task order.

```bash
pixi run --locked python -m checks.cherenkov_rectangle_692 \
  --endpoint 1.45 --constant-logs slurm-25660_[1-6].out
pixi run --locked python -m checks.cherenkov_rectangle_692 \
  --endpoint 1.47 --constant-logs slurm-25660_[7-9].out slurm-25660_1[0-2].out
```

The windows span 0.25–2.25 µm in x and ±2 µm in y. Yields are in
millionths of a photon per incident electron over 1.5–3 eV. Report
the standard error across six histories after pairing the solvers.
The two distances are alternatives for the same emitted field.

| Index | Distance from exit | Disk mean ± SEM | Joint minus disk ± SEM | Relative difference |
| ---: | ---: | ---: | ---: | ---: |
| 1.45 | 1 µm | 920.80 ± 2.33 | −0.472 ± 0.049 | −0.051% |
| 1.45 | 2 µm | 698.94 ± 1.37 | −2.049 ± 0.013 | −0.293% |
| 1.47 | 1 µm | 1094.96 ± 2.52 | −0.352 ± 0.064 | −0.032% |
| 1.47 | 2 µm | 805.00 ± 1.68 | −2.800 ± 0.020 | −0.348% |

The largest individual band difference was 0.351% in magnitude.
At index 1.45 the largest sampled spectral difference was −1.951%
on primary 3 at 1.5 eV. At 1.47 it was −2.372% on primary 1 at
1.875 eV. Both occurred at 2 µm and are pinned by
`test_endpoint_window_extrema`. The 17→33 energy refinement moved
mean band comparisons by less than 0.025 percentage points. Combined
disk refinement changed window spectra by less than 0.027% on shared
energies. Individual absorbed-energy differences stayed below 0.336%
for the synthetic ramp and triangle responses. Neither response
represents measured hardware.

The [hemisphere comparison](cherenkov-joint-face-energy.md#hemisphere-comparison-with-a-finite-rim)
gave mean photon differences of −2.065% downstream and −57.372%
upstream at index 1.45, and −1.799% and −63.343% at 1.47.
The film faces plus guided energy differed from total disk energy by
+0.011% and +0.033% respectively. The disk estimates spanned
0.006281–0.007573 eV. Only the 4.60 eV analytic bound enters the
feedback check. Endpoint agreement in these windows gives no
interpolation guarantee for a resonant field, other path populations
or rectangular sidewalls.

## Population coverage

Separate seed-29 CPU samples used 256 incident electrons each in
1 µm of silica with screened Rutherford transport and FP64 midpoint
settings. All crossed the slab. Apply the constant-index control at
1.46 to the transported rows for a disk of radius 2 µm. The original
proof at revision `e1bd85369` required $t\le0.07$, clearance at least
1.92 µm and $1.37\le c/v\le1.39$. It covered 171 of the 230 keV paths
and excluded 175 keV by speed. The wider proof gives the following
counts. The two refusal columns are disjoint.

| Incident energy | Above $t=0.40$ | Insufficient clearance only | Passed individually |
|---:|---:|---:|---:|
| 175 keV | 5 | 1 | 250 |
| 230 keV | 1 | 0 | 255 |

Every individual pass has a ceiling below 1% of its continuous loss.
Transport draws depend on batch size. The six-path window comparisons
above cannot establish detector accuracy for these populations.

`_screened_disk_passages` requires all local incident IDs and applies
the bound to each complete primary before returning any paths for
scoring. It refuses the entire batch on a failure, identifying the
offending ID. Both 256-electron batches fail. Averaging the losses first
could hide an unsupported passage. Dropping failed paths would change
the sampled population. An out-of-domain path has unknown emitted
energy, even if the other paths pass. Reproduce the population check with
`test_screen_refuses_population_with_unsupported_deflections` in
`tests/montecarlo/spectrum/test_cherenkov_disk_feedback.py`.
