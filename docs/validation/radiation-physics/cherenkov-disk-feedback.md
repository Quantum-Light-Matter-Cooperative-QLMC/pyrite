# Band energy of one crossing of a lossless disk

Validation: `cherenkov-disk-feedback`

For one prescribed electron, the energy radiated into **all** channels
combined at 1.5–3 eV is at most 4.60 eV under the following assumptions.
Lengths, including the clock $\tau=ct$, are in µm. The nonmagnetic disk
has thickness $d=1$, vacuum outside, and a homogeneous real scalar index
$n_0=1.45\le n\le N=1.47$ constant across the requested band. The path crosses
once in increasing $z$, stays at least 1.92 from the rim in the disk and
continues on two straight constant-speed vacuum legs. Everywhere the unit
tangent has transverse component of magnitude at most $t=0.07$, and
$b=1.37\le c/v\le 1.39$. Put $L=(1-t^2)^{-1/2}$, so $ds/dz\le L$
for arc length $s$.

This is an upper bound on energy removed into the radiation field.
A narrow resonance can redistribute that energy. The bound gives neither
a pointwise spectral ceiling nor a detector accuracy estimate. It does
not apply to a dispersive silica table.

## A local quadratic form

Use Poynting balance {cite:p}`jackson1999classical` (§6.7) and the full
weighted Maxwell evolution of {cite:t}`denittis2018` (arXiv version,
Eqs. 3.8–3.11). Write $M$ for the self-adjoint generator in the $\tau$
coordinate, $F$ for a compact current packet with the inverse material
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
at its face and increase outwards. Set $r=7/4$ and $s_j=0.68r^j$.
Use weight one up to $s_0$, falling linearly to zero at $s_1=1.19$,
for the near packet. Add a continuous triangular hat on each triple
$(s_j,s_{j+1},s_{j+2})$, rising from zero to one then falling to zero.
These weights sum to one.

- For the interior compare with an infinite film using $T=2$.
  The maximum clock difference plus $T$ is $1.39Ld+2<3.40<3.84$.
- For each near packet use the same film and $T$ separately.
  The comparison holds since $1.39s_1+2=3.6541<2(1.92-ts_1)=3.6734$.
- For each hat compare with vacuum using $T=0.78$. The distance to
  the disk is at least $s/L$. The worst pair is the two ends since
  $1.39>1/L$. At the first hat $1.39(s_2-s_0)+0.78<2.730$
  while $(s_2+s_0)/L>2.755$. The margin grows with $j$.

There is no assumption about return times between different packets.
Use the triangle inequality on the **band amplitudes** for their sum.

## Filters and moments

Inside $\lvert\tau\rvert\le T/2$ take $g=(2/T)\sum_{j=1}^m a_j\cos(2\pi j\tau/T)$,
zero outside. For the film take $a=(-0.34,0.60,1.11,1.08,0.91)$ and
for vacuum $a=(1.1,1.1)$. Both filters vanish at their endpoints.
With $\operatorname{sinc}(x)=\sin(x)/x$ continued at zero,

$$
G(k)=\sum_{j=1}^m a_j\left[
\operatorname{sinc}(kT/2-j\pi)+\operatorname{sinc}(kT/2+j\pi)\right].
$$

A reproducible enclosure uses $k=i/1000$ for integers $7600\le i\le15210$,
covering the band in inverse µm. The grid minima exceed 1.012 and 1.024,
respectively. To check with rational arithmetic substitute
$3.141592653589793$ for $\pi$ and sum
$\sum_{l=0}^{65}(-1)^l x^{2l}/(2l+1)!$ for each sinc. The truncation
error is at most $31^{132}/133!$ by integrating the cosine remainder.
The change from rounding $\pi$ is below $10^{-13}$ in $G$ since
$\lvert\operatorname{sinc}'\rvert\le1/2$. Between samples allow
$0.0005(T/2)\sum_j\lvert a_j\rvert$ by the same derivative bound.
Thus both transforms exceed one throughout, including the reflected band.

Write $M_p=\int_0^\infty k^p G(k)^2\,dk$. Parseval for the compact
primitive, filter and derivative gives

$$
M_p=\frac{2\pi}{T}\sum_j a_j^2(2\pi j/T)^p,\qquad p=-2,0,2 .
$$

Use the film moments $C=M_{-2}<0.14277$, $A=M_0<11.631$,
$B=M_2<1612.62$ and the vacuum value $C_v=M_{-2}<0.18777$.
The odd moments needed below satisfy $M_1\le\sqrt{AB}$ and
$M_{-1}\le\sqrt{AC}$ by Cauchy–Schwarz.

## Interior energy

Set $P=\alpha\hbar c<0.00730\times0.19733$ eV µm and
$V=\sqrt{N^2-1}$. From the [film calculation](cherenkov-film-feedback.md)
the vacuum channels carry $P\|k\mathbf I\|^2/(4\pi^2)$ per $dk\,d\Omega$
before filtering, where $\mathbf I$ contains both polarization overlaps.
For transverse direction cosine $u$, each internal reciprocal field has
summed plane-wave amplitude at most one. Its normal component is at most
$u/n$ for TM and zero for TE. The transverse TE and TM projections use
orthogonal components of the path. Hence $\|\mathbf I\|\le d(u/n_0+tL)$.
The full-sphere mean of $u^2$ is $2/3$.

For each [guided branch](cherenkov-guided-spectrum.md) use
$P k\langle\lvert L_m\rvert^2\rangle_\phi/I_m$ per $dk$, with the
azimuthal mean, overlap $L_m$ and profile norm $I_m$ defined there.
For profile $f$, transverse propagation constant $\kappa$ and normal
wave number $h$, the core norm is $\int f^2\,dz$ for TE and
$n^{-2}\int f^2\,dz$ for TM. Dropping the positive exterior norm and
applying Cauchy–Schwarz gives

$$
\frac{\lvert L_{m,\rm TE}\rvert^2}{I_{m,\rm TE}}\le d(tL)^2,\qquad
\frac{\lvert L_{m,\rm TM}\rvert^2}{I_{m,\rm TM}}
\le dL^2\frac{\int[(f')^2+\kappa^2 f^2]\,dz}{k^2 n^2\int f^2\,dz}
\le dL^2 .
$$

Here the integrals span the core. Indeed $f''=-h^2 f$, the decaying
boundary conditions give $[ff']\le0$, and $h^2+\kappa^2=n^2k^2$.
With at most $1+kdV/\pi$ modes per polarization, integrating the two
channel families against $G^2$ gives

$$
U_{\rm in}\le P\left[
\frac{d^2 B}{\pi}\left(\frac{\sqrt{2/3}}{n_0}+tL\right)^2
+dL^2(1+t^2)\left(\sqrt{AB}+\frac{dV}{\pi}B\right)
\right]<1.301\ {\rm eV}.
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
U_{\rm near,rad}\le \frac{8PA}{\pi}
\left[b\ln\left(\frac{b+1}{b-1}\right)-2\right],
$$

where the bracket is the mean of $(1-x^2)/(b-x)^2$ on $[-1,1]$.

For a guided wave let $D=b-Nt>0$ and $\Delta=s_1-s_0$.
Write the exterior exponential as $e^{-\lambda s}$, with
$\operatorname{Re}\lambda\ge0$ and $\lvert\operatorname{Im}\lambda\rvert\ge kD$
on either leg. Its integral against the near weight is

$$
\frac{1}{\lambda}\left(1-\frac{e^{-\lambda s_0}-e^{-\lambda s_1}}
{\Delta\lambda}\right).
$$

The bracket has modulus at most $\min(2,1+R/k)$, $R=2/(\Delta D)$,
since the quotient is also a ramp average of the exponential.
TE contributes a projection at most $t$. For TM the normal and
tangential fields are in quadrature, so the squared projection is at
most $N^2+t^2V^2$. The core integrals give $I_m\ge d/2$ for TE and
$I_m\ge d/(2N^2)$ for TM since $(-1)^m\sin(hd)>0$.
Using the cap 2 for the constant in the mode count and $1+R/k$
for its term linear in $k$ yields

$$
U_{\rm near,guided}\le
\frac{2P[t^2+N^2(N^2+t^2V^2)]}{dD^2}
\left[4\sqrt{AC}+\frac{dV}{\pi}(\sqrt A+R\sqrt C)^2\right].
$$

Together these give $U_{\rm near}<0.128$ eV on each leg.

## Infinite legs and coherent sum

The distributional second derivative of hat $j$ has total variation
$Q r^{-j}$ with $Q=2[(s_1-s_0)^{-1}+(s_2-s_1)^{-1}]$.
Two integrations by parts give
$\|k\mathbf I\|\le Qr^{-j}\sqrt{1-x^2}/[k(b-x)^2]$.
The mean of $(1-x^2)/(b-x)^4$ on $[-1,1]$ is $2/[3(b^2-1)^2]$.
Consequently the series converges absolutely in the band energy norm,

$$
\sum_{j\ge0}\sqrt{U_j}
\le\frac{Q}{1-1/r}\sqrt{\frac{2P C_v}{3\pi(b^2-1)^2}}
<0.125\ \sqrt{\rm eV}.
$$

The partial sums taper the current to zero over progressively longer
distances. This limit keeps the semi-infinite straight legs without a
sudden stop at a distant artificial endpoint. Restoring both legs gives

$$
U_{\rm disk}
\le\left[\sqrt{1.301}+2(\sqrt{0.128}+0.125)\right]^2\,{\rm eV}
<4.44\,{\rm eV}<4.60\,{\rm eV}.
$$

Each term in the energy estimates has units of $P$ divided by length.
Signs of the electron charge and of the exterior phase do not affect
the inequalities. At normal incidence all TE terms vanish if evaluated
with $t=0$. Restricting to a sub-band preserves the bound, which need
not vanish with bandwidth since the filters stay fixed.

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
$10^7$ Å per mm, so 19200 Å is the required clearance. Convexity of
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
index agrees with the upward rounding above. The separate filter test
uses rational samples in $kT/(2\pi)$ and a second-derivative bound
between samples. The tolerances bound series and interpolation errors.
No measured yield or hardware parity enters the comparison.

**Verdict** — rederived for the prescribed disk and band.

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
less. They sample only part of the 0.07 feedback limit.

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

A separate seed-29 CPU sample used 256 incident 230 keV electrons in
1 µm of silica with the same screened Rutherford transport and FP64
midpoint settings. All 256 crossed the slab. Of these, 85 had at least
one row outside the transverse direction limit of 0.07. The other 171
passed the energy screen at index 1.46. The transport draws depend on
batch size, so the six-path comparisons above cannot establish coverage
for this population.

`_screened_disk_passages` requires all local incident IDs and applies
the bound to each complete primary before returning any paths for
scoring. It refuses the entire batch on a failure, identifying the
offending ID. Averaging the losses first could hide an unsupported
passage. Dropping failed paths would change the sampled population.
An out-of-domain path has unknown emitted energy, even if the other
paths pass. Reproduce the population check with
`test_screen_refuses_population_with_unsupported_deflections` in
`tests/montecarlo/spectrum/test_cherenkov_disk_feedback.py`.
